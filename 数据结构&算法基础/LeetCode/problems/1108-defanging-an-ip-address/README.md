# 1108. IP 地址无效化

[力扣中国站原题](https://leetcode.cn/problems/defanging-an-ip-address/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把给定文本中每个英文点号替换为带方括号的点号，保持其余字符不变。

## 按固定字符串替换分隔符

一次调用字符串的字面替换方法，让每个原始点号变为三个字符。

## 为什么成立

目标子串只有一个字符，不存在匹配重叠。替换只扫描原串，因此新结果中的点号不会再次展开。

## Python 3 实现

```python
class Solution:
    def defangIPaddr(self, address):
        return address.replace(".", "[.]")
```

时间为 O(n)，辅助空间为 O(n)，含结果。

## 边界与验证

题目已保证输入格式合法，无须额外解析各数字段。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
