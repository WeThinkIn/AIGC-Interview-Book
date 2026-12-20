class Codec:
    def __init__(self):
        self.urls = []

    def encode(self, longUrl):
        key = len(self.urls)
        self.urls.append(longUrl)
        return "https://tinyurl.com/" + str(key)

    def decode(self, shortUrl):
        return self.urls[int(shortUrl.rsplit("/", 1)[1])]
