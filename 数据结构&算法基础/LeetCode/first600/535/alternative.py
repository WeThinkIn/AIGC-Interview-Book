class Codec:
    def __init__(self):
        self.urls = {}
        self.keys = {}

    def encode(self, longUrl):
        if longUrl not in self.keys:
            key = "https://tinyurl.com/" + format(len(self.keys), "x")
            self.keys[longUrl] = key
            self.urls[key] = longUrl
        return self.keys[longUrl]

    def decode(self, shortUrl):
        return self.urls[shortUrl]
