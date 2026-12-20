class Solution:
    def areNumbersAscending(self, s):
        last = 0
        for token in s.split():
            if token[0].isdigit():
                x = int(token)
                if x <= last:
                    return False
                last = x
        return True
