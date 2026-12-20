# 535. TinyURL 的加密与解密

中等 · 算法 · [原题](https://leetcode.cn/problems/encode-and-decode-tinyurl/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../534/README.md) · [下一题](../536/README.md)

设计一组短链接编解码操作，使同一服务能从短链接恢复对应的长链接。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/encode-and-decode-tinyurl/submissions/764054102/) | 739/739 | 54 ms | 40.00% | 19.1 MB | 54.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/encode-and-decode-tinyurl/submissions/764161230/) | 739/739 | 50 ms | 74.00% | 19.2 MB | 20.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用追加位置作为短链接编号

长链接依次追加到列表，编号就是追加前的列表长度。编码时把编号写入短地址，解码时取最后一段编号并按下标取回。

### 为什么成立

列表只追加不删除，各个下标一经分配就不会再指向其他链接。因此同一实例能恢复所有已经发出的短地址。

时间复杂度为 `每次 O(log(n+1)) 位字符处理`，辅助空间为 `O(n) 个原链接引用`。

### 边界条件

短链接可以不同而原链接相同。这里假定解码输入来自本实例，跨进程服务需要持久化映射。

### Python 3 · 基础解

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

## 双向保存链接与十六进制短编号

对新链接按顺序生成十六进制编号，同时建立正反向字典。重复链接复用之前的短地址，解码直接按完整短地址查表。

新编号等于此前不同链接数量，因此互不重复。正反映射始终指向同一对链接，编码再解码可以取回原值。

时间为 首次编码 O(L+log n)，缓存命中后为期望常数次查表，辅助空间为 O(n) 个映射，另存链接文本。数据仅在同一实例内有效，重复编码不会增加条目。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

用递增编号作为唯一短码，把原网址按编号存在数组里。解码解析末段编号后直接索引。这里只处理同一对象生成的短网址，跨进程使用需要持久化映射。单次耗时由字符串长度决定，存储量与全部网址总长度成正比。

### C++

```cpp
class Solution {
    vector<string> urls;

public:
    string encode(string longUrl) {
        urls.push_back(move(longUrl));
        return "https://tinyurl.com/" + to_string(urls.size() - 1);
    }
    string decode(string shortUrl) {
        return urls.at(stoull(shortUrl.substr(shortUrl.rfind('/') + 1)));
    }
};
```

### Java

```java
public class Codec {
    private final List<String> urls = new ArrayList<>();
    public String encode(String longUrl) {
        urls.add(longUrl);
        return "https://tinyurl.com/" + (urls.size() - 1);
    }
    public String decode(String shortUrl) {
        return urls.get(Integer.parseInt(shortUrl.substring(shortUrl.lastIndexOf('/') + 1)));
    }
}
```

## 本地复核

基础解 通过 1 + 46 组、对照解 通过 1 + 46 组、C++ 通过 1 + 9 组、Java 通过 1 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
