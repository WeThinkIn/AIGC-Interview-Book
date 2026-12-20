# 535. TinyURL 的加密与解密

[力扣中国站原题](https://leetcode.cn/problems/encode-and-decode-tinyurl/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/encode-and-decode-tinyurl/submissions/764161230/)已核对 739/739 个用例。运行时间 50 ms，击败 **74.00%**，内存 19.2 MB，击败 20.00%。 [查看同语言对比](../../官方判题.md)

设计一组短链接编解码操作，使同一服务能从短链接恢复对应的长链接。

## 用追加位置作为短链接编号

长链接依次追加到列表，编号就是追加前的列表长度。编码时把编号写入短地址，解码时取最后一段编号并按下标取回。

## 为什么成立

列表只追加不删除，各个下标一经分配就不会再指向其他链接。因此同一实例能恢复所有已经发出的短地址。

## Python 3 实现

```python
class Codec:
    def __init__(self):
        self.urls = []

    def encode(self, longUrl):
        key = len(self.urls)
        self.urls.append(longUrl)
        return "https://tinyurl.com/" + str(key)

    def decode(self, shortUrl):
        return self.urls[int(shortUrl.rsplit("/", 1)[1])]
```

时间为 每次 O(log(n+1)) 位字符处理，辅助空间为 O(n) 个原链接引用。

## 对照实现 · 双向保存链接与十六进制短编号

对新链接按顺序生成十六进制编号，同时建立正反向字典。重复链接复用之前的短地址，解码直接按完整短地址查表。

新编号等于此前不同链接数量，因此互不重复。正反映射始终指向同一对链接，编码再解码可以取回原值。

时间为 首次编码 O(L+log n)，缓存命中后为期望常数次查表，辅助空间为 O(n) 个映射，另存链接文本。数据仅在同一实例内有效，重复编码不会增加条目。

```python
class Codec:
    def __init__(self):
        self.urls = {}
        self.keys = {}

    def encode(self, longUrl):
        if longUrl not in self.keys:
            key = "https://tinyurl.com/" + format(len(self.keys), "x")
            self.keys[longUrl] = key
            self.urls[key] = longUrl
        return self.keys[longUrl]

    def decode(self, shortUrl):
        return self.urls[shortUrl]
```

## 边界与验证

短链接可以不同而原链接相同。这里假定解码输入来自本实例，跨进程服务需要持久化映射。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 哈希表 · 字符串 · 哈希函数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
