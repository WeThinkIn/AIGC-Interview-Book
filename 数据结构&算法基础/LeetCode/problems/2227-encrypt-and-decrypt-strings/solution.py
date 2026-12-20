from collections import Counter


class Encrypter:
    def __init__(self, keys, values, dictionary):
        self.table = dict(zip(keys, values))
        self.freq = Counter()
        for word in dictionary:
            code = self.encrypt(word)
            if code:
                self.freq[code] += 1

    def encrypt(self, word1):
        try:
            return "".join(map(self.table.__getitem__, word1))
        except KeyError:
            return ""

    def decrypt(self, word2):
        return self.freq[word2]
