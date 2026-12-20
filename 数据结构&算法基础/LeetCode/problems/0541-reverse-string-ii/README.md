# 541. 反转字符串 II

[力扣中国站原题](https://leetcode.cn/problems/reverse-string-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/reverse-string-ii/submissions/764054358/)已核对 60/60 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 96.24%。 [查看同语言对比](../../官方判题.md)

每隔 2k 个字符翻转这一块的前 k 个字符。

## 按两倍步长分块拼接

每块先追加逆序的前半段，再追加未改动的后半段。切片越过末尾时自动截断。

## 为什么成立

步长正好等于块长，每个字符只属于一块。对最后不足 k 的一块，前半切片覆盖全部剩余字符而后半切片为空。

## Python 3 实现

```python
class Solution:
    def reverseStr(self, s, k):
        pieces = []
        for i in range(0, len(s), 2 * k):
            pieces.append(s[i : i + k][::-1])
            pieces.append(s[i + k : i + 2 * k])
        return "".join(pieces)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

k 大于整串长度时需要反转整个字符串。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
