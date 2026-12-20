class Solution:
    def maximumBinaryString(self, binary):
        z = binary.count("0")
        if z < 2:
            return binary
        pos = binary.index("0") + z - 1
        return "1" * pos + "0" + "1" * (len(binary) - pos - 1)
