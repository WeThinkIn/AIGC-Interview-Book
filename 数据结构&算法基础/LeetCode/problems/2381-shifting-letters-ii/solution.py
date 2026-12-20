class Solution:
    def shiftingLetters(self, s, shifts):
        diff = [0] * (len(s) + 1)
        for left, right, direction in shifts:
            step = 2 * direction - 1
            diff[left] += step
            diff[right + 1] -= step
        out = []
        value = 0
        for i, ch in enumerate(s):
            value += diff[i]
            out.append(chr((ord(ch) - 97 + value) % 26 + 97))
        return "".join(out)
