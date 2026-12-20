class Solution:
    def uniqueMorseRepresentations(self, words):
        codes = ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --..".split()
        table = str.maketrans({chr(i + 97): v for i, v in enumerate(codes)})
        return len({w.translate(table) for w in words})
