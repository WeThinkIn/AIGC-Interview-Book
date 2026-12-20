class Solution:
    def inventoryManagement(self, stock: list[int]) -> int:
        candidate = None
        count = 0
        for product in stock:
            if count == 0:
                candidate = product
            count += 1 if product == candidate else -1
        return candidate
