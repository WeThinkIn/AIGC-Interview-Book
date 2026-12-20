class Solution:
    def reverseWords(self, s):
        def flip(a, b):
            while a < b:
                s[a], s[b] = s[b], s[a]
                a += 1
                b -= 1

        flip(0, len(s) - 1)
        start = 0
        for i in range(len(s) + 1):
            if i == len(s) or s[i] == " ":
                flip(start, i - 1)
                start = i + 1
