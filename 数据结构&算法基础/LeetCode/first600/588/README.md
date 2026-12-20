# 588. 设计内存文件系统

困难 · 算法 · [原题](https://leetcode.cn/problems/design-in-memory-file-system/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../587/README.md) · [下一题](../589/README.md)

实现内存文件系统，支持创建多级目录、按名称列举、追加和读取文本。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0588.Design%20In-Memory%20File%20System/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 目录字典与文件分块追加

每个目录用字典按路径分量索引，文件用文本片段列表表示。建目录时按需创建中间层，追加只压入新片段，读取时再拼接。

### 为什么成立

同一路径的分量序列始终定位到同一节点。目录与文件使用不同容器，因此能区分排序列举子项和只返回文件名两种行为。

时间复杂度为 `路径查找期望 O(P)，列目录另需 O(k log(k+1)) 次名称比较，读文件另需 O(S)`，辅助空间为 `存储 O(D+S)，D 为所有目录项名称总长，S 为文件总长`。

### 边界条件

根路径不含有效分量。只在创建目录时补齐路径，读取和列举都不会改变已有结构。

### Python 3

```python
class FileSystem:
    def __init__(self):
        self.root = {}

    def _walk(self, path, create=False):
        node = self.root
        for part in path.split("/"):
            if part:
                node = node.setdefault(part, {}) if create else node[part]
        return node

    def ls(self, path):
        node = self._walk(path)
        if isinstance(node, list):
            return [path.rsplit("/", 1)[1]]
        return sorted(node)

    def mkdir(self, path):
        self._walk(path, True)

    def addContentToFile(self, filePath, content):
        path, name = filePath.rsplit("/", 1)
        self._walk(path).setdefault(name, []).append(content)

    def readContentFromFile(self, filePath):
        return "".join(self._walk(filePath))
```

## C++ 与 Java 的实现细节

按斜线拆分路径，每个目录维护按名称排序的子节点，文件独立保存可追加内容。列出文件时只返回文件名，列出目录按键顺序返回。若路径有 d 层、每层至多 b 个孩子，忽略字符串比较时定位 O(d log(b+1))，另计读写与列出内容的长度。空间与目录节点及文件内容总量成正比。

### C++

```cpp
class FileSystem {
    struct Entry {
        map<string, Entry> children;
        string content;
        bool file = false;
    };
    Entry root;
    Entry& walk(const string& path) {
        Entry* p = &root;
        istringstream in(path);
        string name;
        while (getline(in, name, '/'))
            if (!name.empty()) p = &p->children[name];
        return *p;
    }

public:
    vector<string> ls(string path) {
        auto& p = walk(path);
        if (p.file) return {path.substr(path.rfind('/') + 1)};
        vector<string> out;
        for (auto& [name, v] : p.children)
            out.push_back(name);
        return out;
    }
    void mkdir(string path) {
        walk(path);
    }
    void addContentToFile(string filePath, string content) {
        auto& p = walk(filePath);
        p.file = true;
        p.content += content;
    }
    string readContentFromFile(string filePath) {
        return walk(filePath).content;
    }
};
```

### Java

```java
class FileSystem {
    private static class Entry {
        Map<String, Entry> children = new TreeMap<>();
        StringBuilder content;
    }
    private final Entry root = new Entry();
    private Entry walk(String path) {
        Entry p = root;
        for (String name : path.split("/"))
            if (!name.isEmpty()) p = p.children.computeIfAbsent(name, v -> new Entry());
        return p;
    }
    public List<String> ls(String path) {
        Entry p = walk(path);
        if (p.content != null)
            return Collections.singletonList(path.substring(path.lastIndexOf('/') + 1));
        return new ArrayList<>(p.children.keySet());
    }
    public void mkdir(String path) {
        walk(path);
    }
    public void addContentToFile(String filePath, String content) {
        Entry p = walk(filePath);
        if (p.content == null) p.content = new StringBuilder();
        p.content.append(content);
    }
    public String readContentFromFile(String filePath) {
        return walk(filePath).content.toString();
    }
}
```

## 本地复核

Python 3 通过 6 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
