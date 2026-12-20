# 271. 字符串的编码与解码

中等 · 算法 · [原题](https://leetcode.cn/problems/encode-and-decode-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../270/README.md) · [下一题](../272/README.md)

将字符串列表编码成单个字符串，并能准确解码还原。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0271.Encode%20and%20Decode%20Strings/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 长度前缀和原始内容交替写入

每个字符串前写十进制长度和一个井号。解码只在读长度时寻找井号，进入正文后直接按字符数量跳过。

### 为什么成立

指定长度唯一确定正文终点，即使正文包含分隔符或数字也不会产生歧义。逐项读取后所有字符都被准确消费。

时间复杂度为 `O(L+n)，L 为正文字符总数，n 为串数，按题设长度`，辅助空间为 `O(L+n)，含拼接缓冲`。

### 边界条件

空列表编码为空，单个空字符串则有一个长度为零的前缀。编码解码都按同一字符单位计数。

### Python 3

```python
class Codec:
    def encode(self, strs):
        return "".join(str(len(v)) + "#" + v for v in strs)

    def decode(self, s):
        ans = []
        p = 0
        while p < len(s):
            end = s.index("#", p)
            size = int(s[p:end])
            p = end + 1
            ans.append(s[p : p + size])
            p += size
        return ans
```

## C++ 与 Java 的实现细节

每段先写十进制长度和分隔符，解码读取长度后准确跳过相应字符数。即使原文包含分隔符或空串，边界仍然明确。单次时间与存储 O(编码长度)，不同语言以各自的字符串长度单位往返。

### C++

```cpp
class Codec {
public:
    string encode(vector<string>& strs) {
        string out;
        for (auto& s : strs)
            out += to_string(s.size()) + "#" + s;
        return out;
    }
    vector<string> decode(string s) {
        vector<string> out;
        size_t i = 0;
        while (i < s.size()) {
            auto j = s.find('#', i);
            size_t n = stoull(s.substr(i, j - i));
            out.push_back(s.substr(j + 1, n));
            i = j + 1 + n;
        }
        return out;
    }
};
```

### Java

```java
public class Codec {
    public String encode(List<String> strs) {
        StringBuilder out = new StringBuilder();
        for (String s : strs)
            out.append(s.length()).append('#').append(s);
        return out.toString();
    }
    public List<String> decode(String s) {
        List<String> out = new ArrayList<>();
        int i = 0;
        while (i < s.length()) {
            int j = s.indexOf('#', i);
            int n = Integer.parseInt(s.substring(i, j));
            out.add(s.substring(j + 1, j + 1 + n));
            i = j + 1 + n;
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
