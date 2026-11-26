"""Where uploaded photos live.

Local disk for development, S3 in AWS (set S3_BUCKET). The rest of the app only sees
`put / get / url`, so switching is configuration, not code.
"""
import os

import boto3


class LocalStorage:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, key):
        path = os.path.normpath(os.path.join(self.root, key))
        if not path.startswith(os.path.normpath(self.root) + os.sep):
            raise ValueError("Invalid storage key")
        return path

    def put(self, key, data, content_type):
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    def get(self, key):
        with open(self._path(key), "rb") as f:
            return f.read()

    def delete(self, key):
        try:
            os.remove(self._path(key))
        except FileNotFoundError:
            pass

    def url(self, key):
        return None  # served by the app itself

    def local_path(self, key):
        return self._path(key)


class S3Storage:
    def __init__(self, bucket, prefix, session):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.s3 = session.client("s3")

    def _key(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key, data, content_type):
        self.s3.put_object(Bucket=self.bucket, Key=self._key(key), Body=data, ContentType=content_type,
                           ServerSideEncryption="AES256")

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()

    def delete(self, key):
        self.s3.delete_object(Bucket=self.bucket, Key=self._key(key))

    def url(self, key):
        """Short-lived presigned URL; the bucket itself stays private."""
        return self.s3.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": self._key(key)}, ExpiresIn=300
        )


def make_storage(session, data_dir):
    bucket = os.environ.get("S3_BUCKET")
    if bucket:
        return S3Storage(bucket, os.environ.get("S3_PREFIX", "uploads"), session)
    return LocalStorage(os.path.join(data_dir, "uploads"))
