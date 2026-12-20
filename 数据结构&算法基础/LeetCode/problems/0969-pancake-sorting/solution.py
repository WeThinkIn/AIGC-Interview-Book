class Solution:
    def pancakeSort(self, arr):
        moves = []
        for end in range(len(arr), 1, -1):
            pos = arr.index(end)
            if pos == end - 1:
                continue
            if pos:
                arr[: pos + 1] = arr[pos::-1]
                moves.append(pos + 1)
            arr[:end] = arr[end - 1 :: -1]
            moves.append(end)
        return moves
