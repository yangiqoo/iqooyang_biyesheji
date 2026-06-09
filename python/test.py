import socket

# ========== UDP 配置 ==========
LOCAL_IP   = "0.0.0.0"
LOCAL_PORT = 8080

udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
udp_socket.bind((LOCAL_IP, LOCAL_PORT))

print("==================================")
print(" UDP 服务器已启动，端口：", LOCAL_PORT)


try:
    while True:
        # 接收数据
        data, addr = udp_socket.recvfrom(4096)
        print(f"\n📥 来自 {addr}：{data.decode('utf-8', errors='ignore')}")

        # 回复
        reply = b"Python UDP Reply: " + data
        udp_socket.sendto(reply, addr)
        print(f"📤 已回复：{reply}")

except KeyboardInterrupt:
    print("\n🚪 安全退出")

finally:
    udp_socket.close()