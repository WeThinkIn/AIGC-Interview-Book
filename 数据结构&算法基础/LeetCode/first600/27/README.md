# 27. 移除元素

简单 · 算法 · [原题](https://leetcode.cn/problems/remove-element/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../26/README.md) · [下一题](../28/README.md)

原地移除指定值，题目允许改变其余元素的顺序。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-element/submissions/764033590/) | 116/116 | 0 ms | 100.00% | 19.1 MB | 43.33% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用未处理区末项填补空位

维护尚未确定的区间 [i, size)。发现指定值就从区间尾部拿一项覆盖它并缩短区间，否则把 i 向右移动一格。

### 为什么成立

每一步都让未处理区少一个位置。保留的前缀始终不含指定值，每次缩短右端都恰好净删除一个指定值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

覆盖过来的值也可能等于 val，覆盖后不能立即增加 i。需要保持原顺序时应使用稳定写指针。

### Python 3

```python
class Solution:
    def removeElement(self, nums: list[int], val: int) -> int:
        size = len(nums)
        i = 0
        while i < size:
            if nums[i] == val:
                size -= 1
                nums[i] = nums[size]
            else:
                i += 1
        return size
```

## C++ 与 Java 的实现细节

只写回需要保留的值，写入次数就是有效前缀长度。原相对顺序也会保留。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int removeElement(vector<int>& nums, int val) {
        int size = 0;
        for (int x : nums)
            if (x != val) nums[size++] = x;
        return size;
    }
};
```

### Java

```java
class Solution {
    public int removeElement(int[] nums, int val) {
        int size = 0;
        for (int x : nums)
            if (x != val)
                nums[size++] = x;
        return size;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
