# 1947. 最大兼容性评分和

[力扣中国站原题](https://leetcode.cn/problems/maximum-compatibility-score-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

将学生与导师一对一配对，最大化双方问卷答案相同的题数总和。

## 按已配对导师集合确定下一名学生

先计算任意学生和导师的得分矩阵。掩码表示已用导师集合，置位个数决定已处理的学生数量。枚举其中的导师作为最后一名学生的搭档。

## 为什么成立

固定学生顺序不会影响全部配对的枚举。最后一对选定后，前面的学生只能使用去掉这一位的集合，已知它的最优值便可求出当前最优值。

## Python 3 实现

```python
class Solution:
    def maxCompatibilitySum(self, students, mentors):
        m = len(students)
        scores = [
            [sum(x == y for x, y in zip(s, t)) for t in mentors] for s in students
        ]
        dp = [0] * (1 << m)
        for mask in range(1, 1 << m):
            row = scores[mask.bit_count() - 1]
            dp[mask] = max(
                dp[mask ^ (1 << j)] + row[j] for j in range(m) if mask >> j & 1
            )
        return dp[-1]
```

时间为 O(m²n+m·2^m)，m 为学生数，n 为题数，辅助空间为 O(m²+2^m)。

## 边界与验证

相同问卷的导师也对应不同位置。空集合初始得分为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
