class MyHashMap:
    def __init__(self):
        self.pages = [None] * ((1000000 >> 8) + 1)

    def put(self, key, value):
        i = key >> 8
        if self.pages[i] is None:
            self.pages[i] = [-1] * 256
        self.pages[i][key & 255] = value

    def get(self, key):
        row = self.pages[key >> 8]
        return -1 if row is None else row[key & 255]

    def remove(self, key):
        row = self.pages[key >> 8]
        if row is not None:
            row[key & 255] = -1
