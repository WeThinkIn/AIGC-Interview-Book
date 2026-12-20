class Solution:
    def decodeString(self, s):
        parts = []
        buf = bytearray()
        repeat = 0
        for ch in s:
            if "0" <= ch <= "9":
                repeat = repeat * 10 + ord(ch) - 48
            elif ch == "[":
                parts.append((len(buf), repeat))
                repeat = 0
            elif ch == "]":
                start, copies = parts.pop()
                if copies > 1:
                    buf.extend(buf[start:] * (copies - 1))
            else:
                buf.append(ord(ch))
        return buf.decode("ascii")
