# 1410. HTML 实体解析器

[力扣中国站原题](https://leetcode.cn/problems/html-entity-parser/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

将文本中的六种指定 HTML 实体替换为对应的单个字符，保留其他内容。

## 最后处理与号实体，避免二次解码

先完成五种不会生成新与号的替换，最后才将与号对应的实体解码。

## 为什么成立

合法实体都以与号开头，前五轮替换出的字符也不会构成实体名称的一部分。最后一轮产生的与号不再参与前面的替换，因而每个原始实体只会被解码一次。

## Python 3 实现

```python
class Solution:
    def entityParser(self, text):
        for entity, c in (
            ("&quot;", '"'),
            ("&apos;", "'"),
            ("&gt;", ">"),
            ("&lt;", "<"),
            ("&frasl;", "/"),
            ("&amp;", "&"),
        ):
            text = text.replace(entity, c)
        return text
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

未知名称和缺少分号的片段原样保留。嵌套转义只解除一层。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
