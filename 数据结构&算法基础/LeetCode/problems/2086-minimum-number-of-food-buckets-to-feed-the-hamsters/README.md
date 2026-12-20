# 2086. 喂食仓鼠的最小食物桶数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-food-buckets-to-feed-the-hamsters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

只能在空格中放食物桶，每只仓鼠都要与至少一个桶相邻，求最小桶数。

## 优先在未喂到的仓鼠右侧放桶

从左向右扫描。如果最近一个桶已覆盖当前仓鼠就跳过，否则优先放在右侧空格，右边不可用才放左边。

## 为什么成立

对尚未被覆盖的最左仓鼠，任一解都必须在相邻空格中选一个。右侧能替代左侧喂当前仓鼠，还可能覆盖后续仓鼠，先前仓鼠则已由既有选择保证。

## Python 3 实现

```python
class Solution:
    def minimumBuckets(self, hamsters):
        last = -2
        ans = 0
        for i, c in enumerate(hamsters):
            if c != "H" or last == i - 1:
                continue
            if i + 1 < len(hamsters) and hamsters[i + 1] == ".":
                last = i + 1
            elif i > 0 and hamsters[i - 1] == ".":
                last = i - 1
            else:
                return -1
            ans += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

被夹在两只仓鼠之间的桶可以共用。两侧都无法放置且未被喂到时无解。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
