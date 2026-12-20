# 1363. 形成三的最大倍数

[力扣中国站原题](https://leetcode.cn/problems/largest-multiple-of-three/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

从若干数字中选取并排列，构成最大的三的倍数。

## 按模三余数优先删除最小数位

若总和除以三有余数，优先删除一个相同余数的最小数位。没有时删两个互补余数的最小数位。剩余数字从大到小排列。

## 为什么成立

整除性只取决于数位和。保留更多数位优先，在删除数量相同时保留大数位可使降序排列的结果最大。余数一和二互补，删两位时只需检查另一类。

## Python 3 实现

```python
class Solution:
    def largestMultipleOfThree(self, digits):
        cnt = [0] * 10
        for v in digits:
            cnt[v] += 1
        r = sum(digits) % 3

        def discard(mod):
            for x in range(mod, 10, 3):
                if cnt[x]:
                    cnt[x] -= 1
                    return True
            return False

        if r and not discard(r):
            if not discard(3 - r) or not discard(3 - r):
                return ""
        s = "".join(str(i) * cnt[i] for i in range(9, -1, -1))
        return "0" if s.startswith("0") else s
```

时间为 O(n)，辅助空间为 O(1) 计数，另需 O(n) 构造结果。

## 边界与验证

没有数字可用时返回空串。若只剩若干零，要把它们规范成单个零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
