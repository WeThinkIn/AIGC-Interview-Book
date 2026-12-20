# 482. 密钥格式化

[力扣中国站原题](https://leetcode.cn/problems/license-key-formatting/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/license-key-formatting/submissions/764051837/)已核对 40/40 个用例。运行时间 3 ms，击败 **92.31%**，内存 19.4 MB，击败 89.97%。 [查看同语言对比](../../官方判题.md)

去掉原字符串中的连字符并统一转为大写，从右向左每 k 个字符重新分组。

## 用余数确定首组长度

先清理字符并计算总长度除以 k 的余数。余数非零时先切出短首组，余下部分按固定步长取段并用连字符连接。

## 为什么成立

除首组以外必须都是 k 个字符，所以首组的长度由余数唯一决定。余数为零时每组都刚好 k 个字符。

## Python 3 实现

```python
class Solution:
    def licenseKeyFormatting(self, s, k):
        text = s.replace("-", "").upper()
        head = len(text) % k
        items = [text[:head]] if head else []
        items.extend(text[i : i + k] for i in range(head, len(text), k))
        return "-".join(items)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全为连字符时返回空串。没有短首组时不能额外加入空元素，否则会多出前导连字符。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
