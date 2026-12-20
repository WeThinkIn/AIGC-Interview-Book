# 306. 累加数

[力扣中国站原题](https://leetcode.cn/problems/additive-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/additive-number/submissions/764044008/)已核对 50/50 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

判断数字串能否分成至少三项，每项从第三项起都等于前两项之和。

## 确定前两项后逐项验证

枚举前两个数字的结束位置。之后每个数字的内容和长度都由前两项决定，依次与原串匹配。

## 为什么成立

任意合法分割都对应某一对初始边界。选定后其余位置没有选择余地，若逐项匹配正好耗尽字符串，就构成一个合法序列。

## Python 3 实现

```python
class Solution:
    def isAdditiveNumber(self, num):
        n = len(num)
        for i in range(1, (n - 1) // 2 + 1):
            if i > 1 and num[0] == "0":
                break
            for j in range(i + 1, n):
                if (num[i] == "0" and j > i + 1) or n - j < max(i, j - i):
                    break
                a, b = int(num[:i]), int(num[i:j])
                pos = j
                while pos < n:
                    c = a + b
                    text = str(c)
                    if not num.startswith(text, pos):
                        break
                    a, b = b, c
                    pos += len(text)
                if pos == n:
                    return True
        return False
```

时间为 O(n³)，按题设至多 35 位计，辅助空间为 O(n)。

## 边界与验证

多位数不能以零开头。剩余位数少于前两项的较大位数时不可能容纳下一项。Python 整数能容纳题设长度。

本地通过 2 组公开输入和 83 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
