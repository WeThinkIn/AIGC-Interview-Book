# 402. 移掉 K 位数字

[力扣中国站原题](https://leetcode.cn/problems/remove-k-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/remove-k-digits/submissions/764047874/)已核对 44/44 个用例。运行时间 18 ms，击败 **82.93%**，内存 20.4 MB，击败 30.94%。 [查看同语言对比](../../官方判题.md)

从十进制字符串中恰好删掉 k 位，使剩余整数尽量小。

## 用删除预算换取更小的高位

扫描每个数字时，若它比栈顶小且还能删除，就连续弹栈。扫描结束仍有额度，统一从尾部删除，再清理前导零。

## 为什么成立

等长结果由最早不同的数字决定。在首个下降处，删除较大的前一位能让较小数字提前，优于将机会留到更低位。若所有数字非降，删尾最有利。

## Python 3 实现

```python
class Solution:
    def removeKdigits(self, num, k):
        stack = []
        for c in num:
            while k and stack and stack[-1] > c:
                stack.pop()
                k -= 1
            stack.append(c)
        if k:
            del stack[-k:]
        return "".join(stack).lstrip("0") or "0"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

删除额度为零时不能使用负零作为切片起点。全部删除或只剩零时返回单个零。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
