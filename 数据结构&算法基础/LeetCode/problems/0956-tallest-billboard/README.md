# 956. 最高的广告牌

[力扣中国站原题](https://leetcode.cn/problems/tallest-billboard/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每根支架可不用或放在任一侧，求两侧等高时的最大高度。

## 用两侧高度差压缩动态规划

用高度差 d 映射到较矮侧的最大高度 h。新杆可跳过、放到较高侧，或放到较矮侧。第三种情况会使矮侧高度增加 min(d,杆长)。

## 为什么成立

相同高度差下，两侧同时更高的状态能完成另一状态可做的全部后续选择，且结果不低，因此只需保留最高的一组。

## Python 3 实现

```python
class Solution:
    def tallestBillboard(self, rods):
        dp = {0: 0}
        for rod in rods:
            nxt = dp.copy()
            for d, h in dp.items():
                a = d + rod
                if h > nxt.get(a, -1):
                    nxt[a] = h
                b = abs(d - rod)
                lower = h + min(d, rod)
                if lower > nxt.get(b, -1):
                    nxt[b] = lower
            dp = nxt
        return dp[0]
```

时间为 O(nS)，辅助空间为 O(S)。

## 边界与验证

S 为总杆长。放到矮侧可能反超高侧，新的差取绝对值。无合适组合时返回零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 0-1 背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
