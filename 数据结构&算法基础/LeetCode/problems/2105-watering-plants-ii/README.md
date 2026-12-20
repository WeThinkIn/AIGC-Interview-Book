# 2105. 给植物浇水 II

[力扣中国站原题](https://leetcode.cn/problems/watering-plants-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

两人从两侧依次浇水，不够时补满，最后同遇一株时由余水较多的人处理，求总补水次数。

## 从两端同步维护各自剩余水量

分别跟踪两侧当前水量，遇到本株需求超过余量才补水。两指针相遇时，只需判断两人的较大剩余量能否完成最后一株。

## 为什么成立

两人独立负责各自经过的植物，未相遇前每次补水由余量唯一决定。最后一株无论谁的容量更大，判断是否还需补水只取决于较大余量是否足够。

## Python 3 实现

```python
class Solution:
    def minimumRefill(self, plants, capacityA, capacityB):
        i, j = 0, len(plants) - 1
        a, b = capacityA, capacityB
        ans = 0
        while i < j:
            if a < plants[i]:
                a = capacityA
                ans += 1
            if b < plants[j]:
                b = capacityB
                ans += 1
            a -= plants[i]
            b -= plants[j]
            i += 1
            j -= 1
        return ans + (i == j and max(a, b) < plants[i])
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

偶数株时不再处理中心。余量相同由先手浇，补水次数不受平局规则影响。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
