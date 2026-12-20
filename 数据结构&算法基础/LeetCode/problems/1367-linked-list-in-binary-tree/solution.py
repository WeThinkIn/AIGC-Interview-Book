class Solution:
    def isSubPath(self, head, root):
        masks = {}
        end = 1
        while head:
            masks[head.val] = masks.get(head.val, 0) | end
            end <<= 1
            head = head.next
        target = end >> 1
        stack = [(root, 0)]
        while stack:
            p, bits = stack.pop()
            bits = ((bits << 1) | 1) & masks.get(p.val, 0)
            if bits & target:
                return True
            if p.left:
                stack.append((p.left, bits))
            if p.right:
                stack.append((p.right, bits))
        return False
