class Solution:
    def validUtf8(self, data):
        need = 0
        for b in data:
            if need:
                if b >> 6 != 2:
                    return False
                need -= 1
            elif b < 128:
                continue
            elif b >> 5 == 6:
                need = 1
            elif b >> 4 == 14:
                need = 2
            elif b >> 3 == 30:
                need = 3
            else:
                return False
        return need == 0
