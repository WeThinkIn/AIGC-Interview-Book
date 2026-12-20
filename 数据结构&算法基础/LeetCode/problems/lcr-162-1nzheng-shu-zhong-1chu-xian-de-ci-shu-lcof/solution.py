class Solution:
    def digitOneInNumber(self, num):
        place = 1
        answer = 0
        while place <= num:
            blocks, tail = divmod(num + 1, place * 10)
            answer += blocks * place + min(place, max(0, tail - place))
            place *= 10
        return answer
