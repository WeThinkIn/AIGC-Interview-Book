class Solution:
    def compress(self, chars):
        i = write = 0
        while i < len(chars):
            x = chars[i]
            start = i
            while i < len(chars) and chars[i] == x:
                i += 1
            chars[write] = x
            write += 1
            count = i - start
            if count < 2:
                continue
            left = write
            while count:
                count, digit = divmod(count, 10)
                chars[write] = chr(48 + digit)
                write += 1
            right = write - 1
            while left < right:
                chars[left], chars[right] = chars[right], chars[left]
                left += 1
                right -= 1
        return write
