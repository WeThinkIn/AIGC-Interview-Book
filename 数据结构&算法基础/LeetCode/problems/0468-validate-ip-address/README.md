# 468. 验证IP地址

[力扣中国站原题](https://leetcode.cn/problems/validate-ip-address/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/validate-ip-address/submissions/764051114/)已核对 83/83 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 92.48%。 [查看同语言对比](../../官方判题.md)

依据题目给定的两种地址文本格式，对输入字符串分类。

## 按分隔符校验固定格式

点分格式要求四段十进制数字，分别检查长度、字符、前导零和上界。冒号分隔格式要求八段，每段一至四位十六进制字符。

## 为什么成立

分隔后逐段应用定义中的所有约束，段数与每段都满足时才可能拼回合规文本。两套格式的合法字符互斥，因此混用分隔符时不会误判。

## Python 3 实现

```python
class Solution:
    def validIPAddress(self, queryIP):
        if "." in queryIP:
            parts = queryIP.split(".")
            if len(parts) == 4 and all(
                1 <= len(x) <= 3
                and x.isascii()
                and x.isdigit()
                and (len(x) == 1 or x[0] != "0")
                and int(x) <= 255
                for x in parts
            ):
                return "IPv4"
        elif ":" in queryIP:
            parts = queryIP.split(":")
            if len(parts) == 8 and all(
                1 <= len(x) <= 4 and all(c in "0123456789abcdefABCDEF" for c in x)
                for x in parts
            ):
                return "IPv6"
        return "Neither"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

保留空段才能识别多余分隔符。题目只接受完整八段写法。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
