# 2125. 银行中的激光束数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-laser-beams-in-a-bank/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

同列或不同列的两个设备，只要位于不同行且中间没有其他非空行就能形成光束，求总数。

## 只连接相邻的非空行

统计每行的设备数量，遇到非空行就乘以上一非空行的设备数量并加入答案。

## 为什么成立

相邻两条非空行之间的任何一对设备都满足条件。隔着非空行的设备不能相连，所以这些乘积覆盖全部合法设备对且互不重叠。

## Python 3 实现

```python
class Solution:
    def numberOfBeams(self, bank):
        prev = ans = 0
        for row in bank:
            count = row.count("1")
            if count:
                ans += prev * count
                prev = count
        return ans
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

空行不能清除上次计数。首个非空行没有前驱，贡献为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 字符串 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
