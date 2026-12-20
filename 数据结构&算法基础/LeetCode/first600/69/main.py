class Solution:
    def mySqrt(self, x: int) -> int:
        if x < 2:
            return x
        root = 1 << ((x.bit_length() + 1) // 2)
        while True:
            next_root = (root + x // root) // 2
            if next_root >= root:
                return root
            root = next_root
