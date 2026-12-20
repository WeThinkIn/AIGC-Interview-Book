# 728. 自除数

[力扣中国站原题](https://leetcode.cn/problems/self-dividing-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/self-dividing-numbers/submissions/764155430/)已核对 31/31 个用例。运行时间 7 ms，击败 **59.09%**，内存 19.1 MB，击败 56.06%。 [查看同语言对比](../../官方判题.md)

枚举闭区间内能被自身所有十进制数位整除的正整数。

## 按个位拆分并检查整除

保留原数，用副本逐次除十取余数。遇到零或无法整除的数位即可排除该数。

## 为什么成立

每轮恰好检查原数的一位，全部通过当且仅当每个数位非零且能整除原数。

## Python 3 实现

```python
class Solution:
    def selfDividingNumbers(self, left, right):
        def valid(x):
            y = x
            while y:
                y, d = divmod(y, 10)
                if d == 0 or x % d:
                    return False
            return True

        return [x for x in range(left, right + 1) if valid(x)]
```

时间为 O((r−l+1) log(r+1))，辅助空间为 O(1)，不计结果。

## 边界与验证

零不能作除数。每次整除检查用最初的原数，不能拿去掉部分数位后的商做判断。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
