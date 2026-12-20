class Solution:
    def reverseWords(self, message):
        return " ".join(reversed(message.split()))
