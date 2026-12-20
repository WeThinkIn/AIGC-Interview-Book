class Solution:
    def read(self, buf, n):
        block = [""] * 4
        written = 0
        while written < n:
            size = read4(block)
            take = min(size, n - written)
            buf[written : written + take] = block[:take]
            written += take
            if size < 4:
                break
        return written
