class Solution:
    def strongPasswordCheckerII(self, password):
        if len(password) < 8:
            return False
        mask = 0
        prev = ""
        for ch in password:
            if ch == prev:
                return False
            prev = ch
            if ch.islower():
                mask |= 1
            elif ch.isupper():
                mask |= 2
            elif ch.isdigit():
                mask |= 4
            elif ch in "!@#$%^&*()-+":
                mask |= 8
        return mask == 15
