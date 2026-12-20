# 379. 电话目录管理系统

中等 · 算法 · [原题](https://leetcode.cn/problems/design-phone-directory/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../378/README.md) · [下一题](../380/README.md)

从固定编号范围分配任意空闲号码，支持检测和释放。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0379.Design%20Phone%20Directory/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 空闲号码栈配合占用标记

栈里存放所有当前可分配号码，字节数组标记号码是否占用。申请时弹栈，释放时只把曾被占用的编号放回。

### 为什么成立

每次有效分配都将一个号码从空闲集合移到占用集合，释放完成相反操作，两个容器始终保持一致。

时间复杂度为 `初始化 O(n)，其余操作均摊 O(1)`，辅助空间为 `O(n)`。

### 边界条件

空闲栈为空时返回负一。重复释放同一个号码不会让栈中出现多个副本。

### Python 3

```python
class PhoneDirectory:
    def __init__(self, maxNumbers):
        self.free = list(range(maxNumbers - 1, -1, -1))
        self.used = bytearray(maxNumbers)

    def get(self):
        if not self.free:
            return -1
        x = self.free.pop()
        self.used[x] = 1
        return x

    def check(self, number):
        return not self.used[number]

    def release(self, number):
        if self.used[number]:
            self.used[number] = 0
            self.free.append(number)
```

## C++ 与 Java 的实现细节

把所有空闲号码维护成栈，另设使用标记，防止同一号码被多次释放。初始化和空间 O(n)，分配、查询和归还均为 O(1)。

### C++

```cpp
class PhoneDirectory {
    vector<int> free;
    vector<char> used;

public:
    PhoneDirectory(int maxNumbers) : used(maxNumbers) {
        while (maxNumbers > 0)
            free.push_back(--maxNumbers);
    }
    int get() {
        if (free.empty()) return -1;
        int x = free.back();
        free.pop_back();
        used[x] = 1;
        return x;
    }
    bool check(int number) {
        return !used[number];
    }
    void release(int number) {
        if (used[number]) {
            used[number] = 0;
            free.push_back(number);
        }
    }
};
```

### Java

```java
class PhoneDirectory {
    private final int[] free;
    private final boolean[] used;
    private int len;
    public PhoneDirectory(int maxNumbers) {
        free = new int[maxNumbers];
        used = new boolean[maxNumbers];
        while (maxNumbers > 0)
            free[len++] = --maxNumbers;
    }
    public int get() {
        if (len == 0) return -1;
        int x = free[--len];
        used[x] = true;
        return x;
    }
    public boolean check(int number) {
        return !used[number];
    }
    public void release(int number) {
        if (used[number]) {
            used[number] = false;
            free[len++] = number;
        }
    }
}
```

## 本地复核

Python 3 通过 293 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
