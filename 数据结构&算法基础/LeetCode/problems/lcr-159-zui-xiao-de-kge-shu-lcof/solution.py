class Solution:
    def inventoryManagement(self, stock, cnt):
        if not cnt:
            return []
        if cnt == 1:
            return [min(stock)]
        stock.sort()
        return stock[:cnt]
