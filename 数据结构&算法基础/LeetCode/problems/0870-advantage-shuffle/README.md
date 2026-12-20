# 870. 优势洗牌

[力扣中国站原题](https://leetcode.cn/problems/advantage-shuffle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

重排第一个数组，让对应位置严格大于第二数组的次数尽可能多。

## 从最大对手开始决定争取或让出

按第二数组从大到小处理下标。若己方最大值能严格胜过当前值，就把它放在这里，否则用最小值占位。

## 为什么成立

己方最大值也赢不了时任何安排都必须输掉该位置，放最小值保留了更多选择。若能获胜，把最大值调来，原本能赢当前位置的数也能赢更小对手，交换不会损失胜场。

## Python 3 实现

```python
class Solution:
    def advantageCount(self, nums1, nums2):
        a = sorted(nums1)
        order = sorted(range(len(nums2)), key=nums2.__getitem__, reverse=True)
        left, right = 0, len(a) - 1
        out = [0] * len(a)
        for i in order:
            if a[right] > nums2[i]:
                out[i] = a[right]
                right -= 1
            else:
                out[i] = a[left]
                left += 1
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相等不算胜利。按原下标回填，第二个数组无需改动。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
