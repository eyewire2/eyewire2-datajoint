from caveclient import CAVEclient
from cloudvolume import CloudVolume


class LazyCaveClient:
    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = CAVEclient(*self._args, **self._kwargs)
        return self._client

    def __getattr__(self, name):
        return getattr(self._get_client(), name)

class LazyCloudVolume:
    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs
        self._cv = None

    def _get_cv(self):
        if self._cv is None:
            self._cv = CloudVolume(*self._args, **self._kwargs)
        return self._cv

    def __getattr__(self, name):
        return getattr(self._get_cv(), name)

    def __getitem__(self, key):
        return self._get_cv()[key]

    def __setitem__(self, key, value):
        self._get_cv()[key] = value