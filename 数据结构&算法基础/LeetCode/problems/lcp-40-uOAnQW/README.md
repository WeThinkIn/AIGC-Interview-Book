# LCP 40. 心算挑战

[力扣中国站原题](https://leetcode.cn/problems/uOAnQW/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

从给定卡片中选定数量，使数字总和为最大的偶数。没有可行解时返回零。

## 先取最大的若干张，再做一次改变奇偶性的交换

对值域做计数，按从大到小的顺序取足卡片，并记下已取卡片中最小的奇数与偶数。若总和为奇数，遍历剩余数字，尝试用它替换奇偶性相反的最小入选数字。

## 为什么成立

任何能改变总和奇偶性的方案，都至少包含一次替换异奇偶数字的交换。初始方案中的数字不小于未入选数字，每次额外交换都只会带来非负损失，因此一次最小损失的交换就足够。U 至多为 1000。

## Python 3 实现

```python
class Solution:
    def maximumScore(self, cards, cnt):
        high = max(cards)
        freq = [0] * (high + 1)
        for x in cards:
            freq[x] += 1
        score = 0
        minimum = [10**9, 10**9]
        for x in range(high, 0, -1):
            if not freq[x]:
                continue
            take = min(cnt, freq[x])
            score += take * x
            cnt -= take
            freq[x] -= take
            minimum[x & 1] = x
            if not cnt:
                break
        if score % 2 == 0:
            return score
        answer = 0
        for x in range(high, 0, -1):
            if freq[x]:
                answer = max(answer, score + x - minimum[1 - (x & 1)])
        return answer
```

时间为 O(n+U)，辅助空间为 O(U)。

## 边界与验证

同一个数可能同时存在于入选和未入选部分。只有入选集合中确实有相反奇偶性的数字时，才能完成替换。

本地通过 2 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
