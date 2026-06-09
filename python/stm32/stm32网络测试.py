import socket
local_ip= "0.0.0.0"
local_port = 23208

s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind((local_ip, local_port))

print("wait")
i=0
while True:
    i+=1
    data, addr = s.recvfrom(1024)
    print(f"{data.decode().strip()}     ,from{addr},    COUNT -{i}-")
