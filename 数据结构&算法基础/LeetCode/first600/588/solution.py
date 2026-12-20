class FileSystem:
    def __init__(self):
        self.root = {}

    def _walk(self, path, create=False):
        node = self.root
        for part in path.split("/"):
            if part:
                node = node.setdefault(part, {}) if create else node[part]
        return node

    def ls(self, path):
        node = self._walk(path)
        if isinstance(node, list):
            return [path.rsplit("/", 1)[1]]
        return sorted(node)

    def mkdir(self, path):
        self._walk(path, True)

    def addContentToFile(self, filePath, content):
        path, name = filePath.rsplit("/", 1)
        self._walk(path).setdefault(name, []).append(content)

    def readContentFromFile(self, filePath):
        return "".join(self._walk(filePath))
