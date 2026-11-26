"""Deploy and operate the Property Triage stack from your machine.

Prerequisite: the CloudFormation stack (infra/triage-stack.yaml) exists, and your AWS CLI profile is
the IAM user given as DeployUserName (the stack grants it exactly the rights used here).

    python infra/ops.py deploy          # package code -> S3, sync knowledge docs, rebuild on the instance
    python infra/ops.py smoke           # end-to-end check: health, login, one real triage
    python infra/ops.py logs [-n 50]    # recent app logs from CloudWatch
    python infra/ops.py password        # print the login password (only when you ask)
    python infra/ops.py empty-bucket    # delete all objects so the stack can be deleted
    python infra/ops.py package         # manual VM route: dist/app.zip + vm-setup.sh (no AWS calls)

Options: --stack NAME (default property-triage), --region (default us-east-1).
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile

import boto3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# What goes into the release: the app and its assets, nothing from tests, evaluation, data or venv.
RELEASE_FILES = ["Dockerfile", ".dockerignore", "requirements.txt"]
RELEASE_DIRS = ["templates", "static", "knowledge"]
RELEASE_EXCLUDE_PY = {"test_bedrock.py"}


def outputs(cf, stack):
    s = cf.describe_stacks(StackName=stack)["Stacks"][0]
    if not s["StackStatus"].endswith("_COMPLETE") or "ROLLBACK" in s["StackStatus"]:
        sys.exit(f"Stack {stack} is {s['StackStatus']}; wait for CREATE_COMPLETE / UPDATE_COMPLETE.")
    return {o["OutputKey"]: o["OutputValue"] for o in s.get("Outputs", [])}


def build_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(ROOT)):
            if name.endswith(".py") and name not in RELEASE_EXCLUDE_PY:
                z.write(os.path.join(ROOT, name), name)
        for name in RELEASE_FILES:
            z.write(os.path.join(ROOT, name), name)
        for d in RELEASE_DIRS:
            for base, _, files in os.walk(os.path.join(ROOT, d)):
                for f in files:
                    full = os.path.join(base, f)
                    z.write(full, os.path.relpath(full, ROOT).replace(os.sep, "/"))
        count = len(z.namelist())
    return buf.getvalue(), count


def wait_for_ssm(ssm, instance_id, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        info = ssm.describe_instance_information(Filters=[{"Key": "InstanceIds", "Values": [instance_id]}])
        if info["InstanceInformationList"] and info["InstanceInformationList"][0]["PingStatus"] == "Online":
            return
        print("  waiting for the instance to register with Systems Manager...")
        time.sleep(15)
    sys.exit("Instance never came online in Systems Manager (check the instance role / boot).")


def run_on_instance(ssm, instance_id, commands, timeout=1200):
    cmd = ssm.send_command(InstanceIds=[instance_id], DocumentName="AWS-RunShellScript",
                           Parameters={"commands": commands, "executionTimeout": [str(timeout)]},
                           TimeoutSeconds=600)["Command"]["CommandId"]
    end = time.time() + timeout + 60
    while time.time() < end:
        time.sleep(5)
        try:
            r = ssm.get_command_invocation(CommandId=cmd, InstanceId=instance_id)
        except ssm.exceptions.InvocationDoesNotExist:
            continue
        if r["Status"] in ("Pending", "InProgress", "Delayed"):
            continue
        return r["Status"], r.get("StandardOutputContent", ""), r.get("StandardErrorContent", "")
    return "TimedOut", "", ""


def http(url, auth=None, data=None, headers=None, timeout=20, method=None):
    req = urllib.request.Request(url, data=data, headers=dict(headers or {}), method=method)
    if auth:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"triage:{auth}".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, str(e).encode()


def wait_healthy(url, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        status, body = http(url + "/health", timeout=5)
        if status == 200:
            return json.loads(body)
        time.sleep(10)
    return None


# --------------------------------------------------------------------------
def cmd_deploy(sess, stack):
    out = outputs(sess.client("cloudformation"), stack)
    s3, ssm = sess.client("s3"), sess.client("ssm")
    bucket, instance = out["BucketName"], out["InstanceId"]

    data, count = build_zip()
    s3.put_object(Bucket=bucket, Key="releases/app.zip", Body=data)
    print(f"Uploaded release: {count} files, {len(data) // 1024} KB -> s3://{bucket}/releases/app.zip")

    docs_dir = os.path.join(ROOT, "knowledge", "docs")
    local = {f for f in os.listdir(docs_dir) if f.endswith(".md")}
    for f in sorted(local):
        s3.upload_file(os.path.join(docs_dir, f), bucket, f"knowledge/docs/{f}")
    remote = {o["Key"].rsplit("/", 1)[-1] for o in s3.list_objects_v2(Bucket=bucket, Prefix="knowledge/docs/").get("Contents", [])}
    for stale in remote - local:
        s3.delete_object(Bucket=bucket, Key=f"knowledge/docs/{stale}")
    print(f"Synced {len(local)} knowledge documents -> s3://{bucket}/knowledge/docs/" +
          (f" (removed {len(remote - local)})" if remote - local else ""))

    wait_for_ssm(ssm, instance)
    print("Building and restarting on the instance (first build takes a few minutes)...")
    status, stdout, stderr = run_on_instance(ssm, instance, [
        "for i in $(seq 1 60); do [ -x /opt/triage/deploy.sh ] && break; sleep 5; done",
        "flock /opt/triage/deploy.lock /opt/triage/deploy.sh",
    ])
    print(f"  SSM status: {status}")
    if stdout.strip():
        print("  " + stdout.strip().splitlines()[-1])
    if status != "Success":
        print(stderr[-2000:])
        sys.exit("Deploy failed on the instance (see above, or `python infra/ops.py logs`).")

    health = wait_healthy(out["AppUrl"])
    if not health:
        sys.exit(f"{out['AppUrl']}/health did not respond. Is your IP the one allowed by the stack?")
    print(f"Healthy: model {health['model']}, storage {health['storage']}")
    print(f"\nApp: {out['AppUrl']}  (user 'triage'; password: `python infra/ops.py password` or Secrets Manager)")


def cmd_smoke(sess, stack):
    out = outputs(sess.client("cloudformation"), stack)
    url = out["AppUrl"]
    pw = sess.client("secretsmanager").get_secret_value(SecretId=out["SecretArn"])["SecretString"]
    checks = []

    def check(name, ok, detail=""):
        checks.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))

    status, _ = http(url + "/health")
    check("health endpoint open", status == 200, status)
    status, _ = http(url + "/api/submissions")
    check("API refuses requests without login", status == 401, status)
    status, _ = http(url + "/api/submissions", auth="wrong-password")
    check("API refuses a wrong password", status == 401, status)
    status, body = http(url + "/api/knowledge", auth=pw)
    docs = len(json.loads(body)["documents"]) if status == 200 else 0
    check("knowledge base loaded", docs > 0, f"{docs} documents")

    boundary = "----triage-smoke"
    fields = {"address": "1 Smoke Test Lane, Leeds", "postcode": "LS6 1AA",
              "description": "Two-bed terraced house with a gas combi boiler. Black mould in the bathroom "
                             "corner. Deployment smoke test - safe to delete."}
    body = "".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                   for k, v in fields.items()) + f"--{boundary}--\r\n"
    status, resp = http(url + "/api/submissions", auth=pw, data=body.encode(),
                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    check("submission accepted", status == 202, status)
    if status == 202:
        sid = json.loads(resp)["id"]
        sub, end = None, time.time() + 180
        while time.time() < end:
            time.sleep(5)
            status, resp = http(f"{url}/api/submissions/{sid}", auth=pw)
            sub = json.loads(resp) if status == 200 else None
            if sub and sub["status"] != "processing":
                break
        done = sub and sub["status"] in ("ready", "needs_review")
        check("real triage completed", done, sub and f"{sub['status']}, {sub.get('latency_ms', 0) / 1000:.0f} s, "
                                                    f"{len((sub.get('result') or {}).get('citations', []))} citations"
              + (f", error: {sub['error']}" if sub and sub.get("error") else ""))
        if sub:
            status, _ = http(f"{url}/api/submissions/{sid}", auth=pw, method="DELETE")
            check("test submission deleted", status == 204, status)
    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


def cmd_logs(sess, stack, n):
    out = outputs(sess.client("cloudformation"), stack)
    events = sess.client("logs").filter_log_events(logGroupName=out["LogGroupName"],
                                                   startTime=int((time.time() - 3 * 3600) * 1000))["events"]
    for e in events[-n:]:
        print(time.strftime("%H:%M:%S", time.localtime(e["timestamp"] / 1000)), e["message"].rstrip())
    if not events:
        print("No log events in the last 3 hours.")


def cmd_password(sess, stack):
    out = outputs(sess.client("cloudformation"), stack)
    print(sess.client("secretsmanager").get_secret_value(SecretId=out["SecretArn"])["SecretString"])


def cmd_empty_bucket(sess, stack):
    out = outputs(sess.client("cloudformation"), stack)
    bucket = sess.resource("s3").Bucket(out["BucketName"])
    deleted = sum(len(r.get("Deleted", [])) for r in bucket.objects.all().delete())
    print(f"Deleted {deleted} objects from {out['BucketName']}. Now delete the stack in the CloudFormation console.")


def cmd_package():
    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)
    data, count = build_zip()
    with open(os.path.join(dist, "app.zip"), "wb") as f:
        f.write(data)
    with open(os.path.join(ROOT, "infra", "vm-setup.sh"), "rb") as f:
        script = f.read().replace(b"\r\n", b"\n")       # bash needs LF line endings
    with open(os.path.join(dist, "vm-setup.sh"), "wb") as f:
        f.write(script)
    print(f"dist/app.zip ({count} files, {len(data) // 1024} KB) and dist/vm-setup.sh are ready.")
    print("Also copy your filled-in vm.env (from infra/vm.env.example). See DEPLOY.md, 'Manual VM route'.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["deploy", "smoke", "logs", "password", "empty-bucket", "package"])
    p.add_argument("--stack", default="property-triage")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("-n", type=int, default=40, help="log lines (logs)")
    a = p.parse_args()
    if a.command == "package":
        return cmd_package()
    sess = boto3.Session(region_name=a.region)
    if a.command == "deploy":
        cmd_deploy(sess, a.stack)
    elif a.command == "smoke":
        cmd_smoke(sess, a.stack)
    elif a.command == "logs":
        cmd_logs(sess, a.stack, a.n)
    elif a.command == "password":
        cmd_password(sess, a.stack)
    else:
        cmd_empty_bucket(sess, a.stack)


if __name__ == "__main__":
    main()
