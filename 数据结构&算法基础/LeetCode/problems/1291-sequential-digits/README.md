# 1291. 顺次数

[力扣中国站原题](https://leetcode.cn/problems/sequential-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

返回指定闭区间内每一位都比前一位大一的所有十进制正整数，按升序排列。

## 在递增数字串中按长度枚举连续片段

有效数字必然是 123456789 的一个连续片段。按长度由短到长、起点由左到右枚举，再检查范围。

## 为什么成立

首位不能为零，之后每位恰好增加一，整个候选由首位与长度唯一确定。相同位数下首位较小者更小，因此枚举顺序已经有序。

## Python 3 实现

```python
class Solution:
    def sequentialDigits(self, low, high):
        digits = "123456789"
        ans = []
        for length in range(len(str(low)), min(9, len(str(high))) + 1):
            for i in range(10 - length):
                x = int(digits[i : i + length])
                if low <= x <= high:
                    ans.append(x)
        return ans
```

时间为 固定十进制位数下 O(1)，辅助空间为 O(1)，不含输出。

## 边界与验证

最长只有九位。区间包含合法端点时要一并保留。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
