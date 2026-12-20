class Solution:
    def decorateRecord(self, root):
        if root is None:
            return []
        result, layer = [], [root]
        while layer:
            values = [v.val for v in layer]
            if len(result) % 2:
                values.reverse()
            result.append(values)
            layer = [child for v in layer for child in (v.left, v.right) if child]
        return result
