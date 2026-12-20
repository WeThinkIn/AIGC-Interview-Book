class Solution:
    def countAndSay(self, n: int) -> str:
        data = b"1"
        for _ in range(n - 1):
            out = bytearray()
            emit = out.append
            last = data[0]
            count = 48
            for b in data:
                if b == last:
                    count += 1
                else:
                    emit(count)
                    emit(last)
                    count = 49
                    last = b
            emit(count)
            emit(last)
            data = out
        return data.decode("ascii")
