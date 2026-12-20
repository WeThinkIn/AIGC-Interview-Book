class Solution:
    def compress(self, chars):
        write = i = 0
        while i < len(chars):
            j = i + 1
            while j < len(chars) and chars[j] == chars[i]:
                j += 1
            chars[write] = chars[i]
            write += 1
            count = j - i
            if count > 1:
                power = 1
                while power * 10 <= count:
                    power *= 10
                while power:
                    digit, count = divmod(count, power)
                    chars[write] = chr(48 + digit)
                    write += 1
                    power //= 10
            i = j
        return write
