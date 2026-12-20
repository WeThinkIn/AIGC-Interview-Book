class Solution:
    def decodeMessage(self, key, message):
        letters = "".join(dict.fromkeys(key.replace(" ", "")))
        return message.translate(str.maketrans(letters, "abcdefghijklmnopqrstuvwxyz"))
