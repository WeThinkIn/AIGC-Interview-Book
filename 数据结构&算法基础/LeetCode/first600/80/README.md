# 80. 删除有序数组中的重复项 II

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../79/README.md) · [下一题](../81/README.md)

原地压缩升序数组，每种数字最多留下两项。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/submissions/764035478/) | 170/170 | 1 ms | 79.05% | 20.9 MB | 44.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 检查已写前缀的倒数第二项

前两项可以直接写入。以后把读到的 x 与写指针前两个位置的值比较，不相等才写入。

### 为什么成立

已写前缀是非降序的。若倒数第二项已经等于 x，最后一项也必然等于 x，继续写入就会超量。若不同，前缀中至多有一个 x。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

比较对象是压缩后的有效前缀。若比较原读取位置之前的数，原地改写可能已经改变它。

### Python 3

```python
class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = 0
        for x in nums:
            if write < 2 or nums[write - 2] != x:
                nums[write] = x
                write += 1
        return write
```

## C++ 与 Java 的实现细节

若当前值与有效前缀末尾倒数第二项相同，再写入就会出现第三个相同值。只需一次前向扫描，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int removeDuplicates(vector<int>& nums) {
        int w = 0;
        for (int x : nums)
            if (w < 2 || nums[w - 2] != x) nums[w++] = x;
        return w;
    }
};
```

### Java

```java
class Solution {
    public int removeDuplicates(int[] nums) {
        int w = 0;
        for (int x : nums)
            if (w < 2 || nums[w - 2] != x)
                nums[w++] = x;
        return w;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
